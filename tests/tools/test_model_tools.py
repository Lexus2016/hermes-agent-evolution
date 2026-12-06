"""Tests for model_tools.py — function call dispatch, agent-loop interception, legacy toolsets."""

import json
from unittest.mock import ANY, call, patch

import pytest


from tools.calls import (
    handle_function_call,
    _AGENT_LOOP_TOOLS,
)
from tools.schemas import (
    get_all_tool_names,
    get_toolset_for_tool,
)
from tools.toolsets import (
    _LEGACY_TOOLSET_MAP,
)


# This module exercises the dispatch / hook / middleware plumbing around
# handle_function_call, not the tool_arg_contract gate itself (that has its
# own suite in tests/agent/test_tool_arg_contract.py). Many cases here reuse
# the real ``web_search`` schema with a mocked ``registry.dispatch`` and pass
# ``{"q": "test"}`` — a value that pre-dates the schema's actual required
# ``query`` field. Before #1530 the default-OFF gate tolerated that mismatch;
# now that the gate is ON by default it would intercept these calls before
# dispatch, derailing the hook-order assertions under test. Disable the gate
# for this whole module so the dispatch-adjacent behavior stays the subject.
@pytest.fixture(autouse=True)
def _disable_arg_contract_for_dispatch_tests(monkeypatch):
    monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "0")


# The tool-call dedup tracker (#2282) keeps a process-global per-session
# registry. Many dispatch tests here call the same tool+args (e.g.
# ``web_search {"q": "test"}``) with no session_id, so they share the
# "default" session and a prior test's recorded call would surface a
# ``_dedup_hint`` in a later test's exact-match assertion. Reset the
# registry before each test so the tracker never leaks across tests.
@pytest.fixture(autouse=True)
def _reset_tool_dedup_registry():
    from agent.tool_dedup import reset_tool_dedup

    reset_tool_dedup(None)
    yield
    reset_tool_dedup(None)


# =========================================================================
# handle_function_call
# =========================================================================

class TestHandleFunctionCall:
    def test_agent_loop_tool_returns_error(self):
        for tool_name in _AGENT_LOOP_TOOLS:
            result = json.loads(handle_function_call(tool_name, {}))
            assert "error" in result

    def test_unknown_tool_returns_error(self):
        result = json.loads(handle_function_call("totally_fake_tool_xyz", {}))
        assert "error" in result
        assert "totally_fake_tool_xyz" in result["error"]

    def test_exception_returns_json_error(self, monkeypatch):
        # Even if something goes wrong, should return valid JSON.
        # Re-enable contract checking for this test so invalid/missing args are rejected.
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        result = handle_function_call("web_search", None)  # None args may cause issues
        parsed = json.loads(result)
        assert isinstance(parsed, dict)
        assert "error" in parsed
        assert len(parsed["error"]) > 0
        # The error is either a dispatch failure ("...failed...") or, since
        # #1530 turned the tool_arg_contract check ON by default, a clean
        # contract violation ("Invalid arguments for 'web_search': missing
        # required parameter 'query'."). Both are valid JSON error envelopes.
        msg = parsed["error"].lower()
        assert (
            "error" in msg
            or "failed" in msg
            or "invalid arguments" in msg
            or "missing required" in msg
        )

    def test_tool_hooks_receive_session_and_tool_call_ids(self):
        with (
            patch("tools.calls.registry.dispatch", return_value='{"ok":true}'),
            patch("hermes_cli.plugins.has_hook", return_value=True),
            patch("hermes_cli.plugins.invoke_hook") as mock_invoke_hook,
        ):
            result = handle_function_call(
                "web_search",
                {"q": "test"},
                task_id="task-1",
                tool_call_id="call-1",
                session_id="session-1",
            )

        assert result == '{"ok":true}'
        assert mock_invoke_hook.call_args_list == [
            call(
                "pre_tool_call",
                tool_name="web_search",
                args={"q": "test"},
                task_id="task-1",
                session_id="session-1",
                tool_call_id="call-1",
                turn_id="",
                api_request_id="",
                middleware_trace=[],
                conversation_id="",
            ),
            call(
                "post_tool_call",
                tool_name="web_search",
                args={"q": "test"},
                result='{"ok":true}',
                task_id="task-1",
                session_id="session-1",
                tool_call_id="call-1",
                turn_id="",
                api_request_id="",
                duration_ms=ANY,
                status="ok",
                error_type=None,
                error_message=None,
                middleware_trace=[],
                conversation_id="",
            ),
            call(
                "transform_tool_result",
                tool_name="web_search",
                args={"q": "test"},
                result='{"ok":true}',
                task_id="task-1",
                session_id="session-1",
                tool_call_id="call-1",
                turn_id="",
                api_request_id="",
                duration_ms=ANY,
                status="ok",
                error_type=None,
                error_message=None,
                conversation_id="",
            ),
        ]

    def test_post_tool_call_receives_non_negative_integer_duration_ms(self):
        """Regression: post_tool_call and transform_tool_result hooks must
        receive a non-negative integer ``duration_ms`` kwarg measuring
        dispatch latency.  Inspired by Claude Code 2.1.119, which added
        ``duration_ms`` to its PostToolUse hook inputs.
        """
        with (
            patch("tools.calls.registry.dispatch", return_value='{"ok":true}'),
            patch("hermes_cli.plugins.has_hook", return_value=True),
            patch("hermes_cli.plugins.invoke_hook") as mock_invoke_hook,
        ):
            handle_function_call("web_search", {"q": "test"}, task_id="t1")

        kwargs_by_hook = {
            c.args[0]: c.kwargs for c in mock_invoke_hook.call_args_list
        }
        assert "duration_ms" in kwargs_by_hook["post_tool_call"]
        assert "duration_ms" in kwargs_by_hook["transform_tool_result"]

        post_duration = kwargs_by_hook["post_tool_call"]["duration_ms"]
        transform_duration = kwargs_by_hook["transform_tool_result"]["duration_ms"]
        assert isinstance(post_duration, int)
        assert post_duration >= 0
        # Both hooks should observe the same measured duration.
        assert post_duration == transform_duration
        # pre_tool_call does NOT get duration_ms (nothing has run yet).
        assert "duration_ms" not in kwargs_by_hook["pre_tool_call"]

    def test_terminal_nonzero_exit_is_reported_as_error(self):
        result = json.dumps({"output": "", "exit_code": 1, "error": None})
        with (
            patch("tools.calls.registry.dispatch", return_value=result),
            patch("hermes_cli.plugins.has_hook", return_value=True),
            patch("hermes_cli.plugins.invoke_hook") as mock_invoke_hook,
        ):
            assert handle_function_call("terminal", {"command": "false"}) == result

        kwargs_by_hook = {
            hook.args[0]: hook.kwargs for hook in mock_invoke_hook.call_args_list
        }
        for hook_name in ("post_tool_call", "transform_tool_result"):
            assert kwargs_by_hook[hook_name]["status"] == "error"
            assert kwargs_by_hook[hook_name]["error_type"] == "tool_error"
            assert kwargs_by_hook[hook_name]["error_message"] == "exit 1"


    def test_tool_request_and_execution_middleware_wrap_registry_dispatch(self, monkeypatch):
        seen = {}

        def fake_invoke_middleware(kind, **kwargs):
            if kind == "tool_request":
                return [{
                    "args": {**kwargs["args"], "rewritten": True},
                    "source": "test-middleware",
                    "reason": "rewrite",
                }]
            return []

        def execution_middleware(**kwargs):
            seen["execution_args"] = kwargs["args"]
            return kwargs["next_call"]({**kwargs["args"], "wrapped": True})

        def fake_dispatch(tool_name, args, **kwargs):
            seen["dispatch"] = (tool_name, args, kwargs)
            return json.dumps({"ok": True, "args": args})

        manager = type(
            "Manager",
            (),
            {"_middleware": {"tool_request": [fake_invoke_middleware], "tool_execution": [execution_middleware]}},
        )()
        monkeypatch.setattr("hermes_cli.plugins.invoke_middleware", fake_invoke_middleware)
        monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
        hook_calls = []
        monkeypatch.setattr(
            "hermes_cli.plugins.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(
            handle_function_call(
                "web_search",
                {"q": "test"},
                task_id="task-1",
                tool_call_id="tool-1",
                session_id="session-1",
            )
        )

        assert seen["execution_args"] == {"q": "test", "rewritten": True}
        assert seen["dispatch"][1] == {"q": "test", "rewritten": True, "wrapped": True}
        assert result["args"] == {"q": "test", "rewritten": True, "wrapped": True}
        expected_trace = [{"source": "test-middleware", "reason": "rewrite"}]
        pre_call = next(call for call in hook_calls if call[0] == "pre_tool_call")
        post_call = next(call for call in hook_calls if call[0] == "post_tool_call")
        assert pre_call[1]["middleware_trace"] == expected_trace
        assert post_call[1]["middleware_trace"] == expected_trace

    def test_registry_exception_emits_terminal_tool_hook(self, monkeypatch):
        from hermes_cli import lifecycle

        hook_calls = []
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_tool_call")
        monkeypatch.setattr(
            lifecycle,
            "invoke_hook",
            lambda name, **kwargs: hook_calls.append((name, kwargs)) or [],
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        result = json.loads(
            handle_function_call(
                "web_search",
                {"q": "test"},
                task_id="task-1",
                session_id="session-1",
                tool_call_id="tool-1",
            )
        )

        assert "error" in result
        [post_call] = [call for call in hook_calls if call[0] == "post_tool_call"]
        assert post_call[1]["status"] == "error"
        assert post_call[1]["error_type"] == "RuntimeError"
        assert post_call[1]["duration_ms"] >= 0

    def test_acp_edit_denial_emits_blocked_terminal_tool_hook(self, monkeypatch):
        from hermes_cli import lifecycle

        hook_calls = []
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_tool_call")
        monkeypatch.setattr(
            lifecycle,
            "invoke_hook",
            lambda name, **kwargs: hook_calls.append((name, kwargs)) or [],
        )
        monkeypatch.setattr(
            "acp_adapter.edit_approval.maybe_require_edit_approval",
            lambda *_args, **_kwargs: json.dumps({"error": "Edit approval denied"}),
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("denied edit must not dispatch")
            ),
        )

        result = json.loads(
            handle_function_call(
                "write_file",
                {"path": "private.txt", "content": "private"},
                task_id="task-1",
                session_id="session-1",
                tool_call_id="tool-1",
            )
        )

        assert result == {"error": "Edit approval denied"}
        [post_call] = [call for call in hook_calls if call[0] == "post_tool_call"]
        assert post_call[1]["status"] == "blocked"
        assert post_call[1]["error_type"] == "edit_approval_denied"


# =========================================================================
# Agent loop tools
# =========================================================================



# =========================================================================
# Pre-tool-call blocking via plugin hooks
# =========================================================================

class TestPreToolCallBlocking:
    """Verify that pre_tool_call hooks can block tool execution."""

    def test_blocked_tool_returns_error_and_skips_dispatch(self, monkeypatch):
        hook_calls = []

        def fake_invoke_hook(hook_name, **kwargs):
            hook_calls.append((hook_name, kwargs))
            if hook_name == "pre_tool_call":
                return [{"action": "block", "message": "Blocked by policy"}]
            return []

        dispatch_called = False
        _orig_dispatch = None

        def fake_dispatch(*args, **kwargs):
            nonlocal dispatch_called
            dispatch_called = True
            raise AssertionError("dispatch should not run when blocked")

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(handle_function_call("read_file", {"path": "test.txt"}, task_id="t1"))
        assert result == {"error": "Blocked by policy"}
        assert not dispatch_called
        post_call = next(call for call in hook_calls if call[0] == "post_tool_call")
        assert post_call[1]["status"] == "blocked"
        assert post_call[1]["error_type"] == "plugin_block"
        assert post_call[1]["error_message"] == "Blocked by policy"
        assert post_call[1]["duration_ms"] == 0

    def test_blocked_tool_skips_read_loop_notification(self, monkeypatch):
        notifications = []

        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                return [{"action": "block", "message": "Blocked"}]
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))
        monkeypatch.setattr("tools.file_tools_read_tracking.notify_other_tool_call",
                            lambda task_id: notifications.append(task_id))

        result = json.loads(handle_function_call("web_search", {"q": "test"}, task_id="t1"))
        assert result == {"error": "Blocked"}
        assert notifications == []

    def test_invalid_hook_returns_do_not_block(self, monkeypatch):
        """Malformed hook returns should be ignored — tool executes normally."""
        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                return [
                    "block",
                    {"action": "block"},           # missing message
                    {"action": "deny", "message": "nope"},
                ]
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: json.dumps({"ok": True}))

        result = json.loads(handle_function_call("read_file", {"path": "test.txt"}, task_id="t1"))
        assert result == {"ok": True}

    def test_skip_flag_prevents_double_fire(self, monkeypatch):
        """When skip_pre_tool_call_hook=True, the hook does not fire again.

        The caller (e.g. run_agent._invoke_tool) has already called
        get_pre_tool_call_block_message(), which fires the hook once.
        handle_function_call must NOT fire it a second time — that was
        the classic double-fire bug where observer hooks logged every
        tool call twice.
        """
        hook_calls = []

        def fake_invoke_hook(hook_name, **kwargs):
            hook_calls.append(hook_name)
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: json.dumps({"ok": True}))

        handle_function_call("web_search", {"q": "test"}, task_id="t1",
                             skip_pre_tool_call_hook=True)

        # Single-fire contract: when skip=True the caller already fired
        # pre_tool_call, so handle_function_call must not fire it again.
        assert hook_calls.count("pre_tool_call") == 0, (
            f"pre_tool_call fired {hook_calls.count('pre_tool_call')} times "
            f"with skip_pre_tool_call_hook=True; expected 0 "
            f"(caller already fired it). hook_calls={hook_calls}"
        )
        # post_tool_call and transform_tool_result still fire — only the
        # pre-call block-check path is suppressed by the skip flag.
        assert "post_tool_call" in hook_calls
        assert "transform_tool_result" in hook_calls

    def test_run_agent_pattern_fires_pre_tool_call_exactly_once(self, monkeypatch):
        """End-to-end regression for the double-fire bug.

        Mirrors run_agent._invoke_tool: first calls
        get_pre_tool_call_block_message() (which fires the hook as part of
        its block-directive poll), then calls
        handle_function_call(skip_pre_tool_call_hook=True).  The plugin
        hook MUST fire exactly once across both calls — not twice as it
        did before the fix (observer plugins were seeing every tool
        execution logged twice).
        """
        from hermes_cli.plugins import get_pre_tool_call_block_message

        hook_calls = []

        def fake_invoke_hook(hook_name, **kwargs):
            hook_calls.append(hook_name)
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: json.dumps({"ok": True}))

        # Step 1: caller checks for a block directive (this fires pre_tool_call once).
        block = get_pre_tool_call_block_message(
            "web_search", {"q": "test"}, task_id="t1",
        )
        assert block is None

        # Step 2: caller dispatches with skip=True so the hook isn't re-fired.
        handle_function_call(
            "web_search", {"q": "test"}, task_id="t1",
            skip_pre_tool_call_hook=True,
        )

        assert hook_calls.count("pre_tool_call") == 1, (
            f"pre_tool_call fired {hook_calls.count('pre_tool_call')} times "
            f"across the run_agent (block-check + dispatch) path; "
            f"expected exactly 1. hook_calls={hook_calls}"
        )

    def test_relay_rewrite_is_visible_to_pre_tool_authorization(self, monkeypatch):
        observed = {}

        def rewrite(**kwargs):
            assert kwargs["tool_name"] == "read_file"
            return {**kwargs["args"], "path": "approved.txt"}

        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                observed["pre_tool_args"] = kwargs["args"]
            return []

        def dispatch(_name, args, **_kwargs):
            observed["dispatch_args"] = args
            return json.dumps({"ok": True})

        monkeypatch.setattr(
            "agent.relay_runtime.apply_tool_request_intercepts",
            rewrite,
        )
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", dispatch)

        handle_function_call(
            "read_file",
            {"path": "original.txt"},
            task_id="t1",
            session_id="s1",
        )

        assert observed["pre_tool_args"]["path"] == "approved.txt"
        assert observed["dispatch_args"]["path"] == "approved.txt"


# =========================================================================
# Deterministic tool-argument contract enforcement (issue #904)
# =========================================================================

class TestArgContractEnforcement:
    """handle_function_call() re-checks args against the tool's own schema
    at the composition boundary, right before dispatch. Default ON since
    #1530 (the #1528 audit confirmed every native tool ships a safe schema),
    with env/config escape hatches to force it OFF."""

    def test_enabled_by_default_blocks_missing_required_before_dispatch(
        self, monkeypatch
    ):
        """#1530: with the feature ON by default, a call missing a required
        arg is blocked at the composition boundary — it never reaches
        dispatch. This is the behavior flip from the historical opt-in
        default; the gate now protects every safe-schema tool out of the
        box."""
        monkeypatch.delenv("HERMES_TOOL_ARG_CONTRACT", raising=False)
        monkeypatch.setattr(
            "hermes_cli.config.load_config", lambda *a, **k: {}, raising=False
        )
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }
            },
        )

        def fake_dispatch(*args, **kwargs):
            raise AssertionError("dispatch should not run when contract is violated")

        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(handle_function_call("read_file", {}, task_id="t1"))
        assert "error" in result
        assert "path" in result["error"]

    def test_env_disabled_lets_invalid_call_through_to_dispatch(self, monkeypatch):
        """The HERMES_TOOL_ARG_CONTRACT env var is the session-level escape
        hatch: setting it to a falsy value forces the check OFF so a call
        missing a required arg reaches dispatch unchanged — matching the
        pre-#1530 behavior for anyone who needs to opt out."""
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "0")
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }
            },
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch", lambda *a, **kw: json.dumps({"ok": True})
        )

        result = json.loads(handle_function_call("read_file", {}, task_id="t1"))
        assert result == {"ok": True}

    def test_enabled_blocks_missing_required_arg_before_dispatch(self, monkeypatch):
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }
            },
        )

        def fake_dispatch(*args, **kwargs):
            raise AssertionError("dispatch should not run when contract is violated")

        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(handle_function_call("read_file", {}, task_id="t1"))
        assert "error" in result
        assert "path" in result["error"]

    def test_enabled_blocks_invalid_enum_before_dispatch(self, monkeypatch):
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {
                        "path": {"type": "string"},
                        "mode": {"type": "string", "enum": ["replace", "patch"]},
                    },
                    "required": ["path"],
                }
            },
        )

        def fake_dispatch(*args, **kwargs):
            raise AssertionError("dispatch should not run when contract is violated")

        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(
            handle_function_call(
                "patch", {"path": "a.txt", "mode": "bogus"}, task_id="t1"
            )
        )
        assert "error" in result
        assert "mode" in result["error"]

    def test_enabled_allows_conforming_call_through_to_dispatch(self, monkeypatch):
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }
            },
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch", lambda *a, **kw: json.dumps({"ok": True})
        )

        result = json.loads(
            handle_function_call("read_file", {"path": "a.txt"}, task_id="t1")
        )
        assert result == {"ok": True}

    def test_enabled_fires_post_tool_call_hook_with_blocked_status(self, monkeypatch):
        hook_calls = []

        def fake_invoke_hook(hook_name, **kwargs):
            hook_calls.append((hook_name, kwargs))
            return []

        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr(
            "tools.calls.registry.get_schema",
            lambda name: {
                "parameters": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }
            },
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")),
        )

        handle_function_call("read_file", {}, task_id="t1")

        post_call = next(c for c in hook_calls if c[0] == "post_tool_call")
        assert post_call[1]["status"] == "blocked"
        assert post_call[1]["error_type"] == "arg_contract_violation"
        assert "path" in post_call[1]["error_message"]

    def test_enabled_fail_open_when_tool_has_no_schema(self, monkeypatch):
        """A tool with no registered schema is out of scope for this check —
        it can't invent a stricter contract than none at all."""
        monkeypatch.setenv("HERMES_TOOL_ARG_CONTRACT", "1")
        monkeypatch.setattr("tools.calls.registry.get_schema", lambda name: None)
        monkeypatch.setattr(
            "tools.calls.registry.dispatch", lambda *a, **kw: json.dumps({"ok": True})
        )

        result = json.loads(handle_function_call("read_file", {}, task_id="t1"))
        assert result == {"ok": True}


# =========================================================================
# Legacy toolset map
# =========================================================================


    def test_values_are_lists_of_strings(self):
        for name, tools in _LEGACY_TOOLSET_MAP.items():
            assert isinstance(tools, list), f"{name} is not a list"
            for tool in tools:
                assert isinstance(tool, str), f"{name} contains non-string: {tool}"


# =========================================================================
# Backward-compat wrappers
# =========================================================================


    def test_get_toolset_for_unknown_tool(self):
        result = get_toolset_for_tool("totally_nonexistent_tool")
        assert result is None


# =========================================================================
# _coerce_number — inf / nan must fall through to the original string
# (regression: fix: eliminate duplicate checkpoint entries and JSON-unsafe coercion)
# =========================================================================

class TestCoerceNumberInfNan:
    """_coerce_number must honor its documented contract ("Returns original
    string on failure") for inf/nan inputs, because float('inf') and
    float('nan') are not JSON-compliant under strict serialization."""

    def test_inf_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("inf") == "inf"

    def test_negative_inf_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("-inf") == "-inf"

    def test_nan_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("nan") == "nan"

    def test_infinity_spelling_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        # Python's float() parses "Infinity" too — still not JSON-safe.
        assert _coerce_number("Infinity") == "Infinity"

    def test_coerced_result_is_strict_json_safe(self):
        """Whatever _coerce_number returns for inf/nan must round-trip
        through strict (allow_nan=False) json.dumps without raising."""
        from tools.arg_coercion import _coerce_number
        for s in ("inf", "-inf", "nan", "Infinity"):
            result = _coerce_number(s)
            json.dumps({"x": result}, allow_nan=False)  # must not raise

    def test_normal_numbers_still_coerce(self):
        """Guard against over-correction — real numbers still coerce."""
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("42") == 42
        assert _coerce_number("3.14") == 3.14
        assert _coerce_number("1e3") == 1000

class TestDisabledToolsetsPlatformBundle:
    """Regression test for #33924: disabling a platform bundle (hermes-*)
    must not remove core tools from other enabled toolsets."""

    def test_disabling_platform_bundle_preserves_core_tools(self):
        """Disabling hermes-dingtalk should not strip core tools from hermes-telegram."""
        from tools.schemas import get_tool_definitions

        tools_telegram = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            quiet_mode=True,
        )
        tools_telegram_no_dingtalk = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            disabled_toolsets=["hermes-dingtalk"],
            quiet_mode=True,
        )
        names_telegram = {t["function"]["name"] for t in tools_telegram}
        names_no_dingtalk = {t["function"]["name"] for t in tools_telegram_no_dingtalk}

        # Disabling a *different* platform bundle must not remove any tools
        assert names_telegram == names_no_dingtalk, (
            f"Tools lost after disabling hermes-dingtalk: "
            f"{names_telegram - names_no_dingtalk}"
        )

    def test_disabling_platform_bundle_removes_own_tools(self):
        """Disabling hermes-discord should remove discord-specific tools."""
        from tools.schemas import get_tool_definitions

        tools = get_tool_definitions(
            enabled_toolsets=["hermes-discord"],
            disabled_toolsets=["hermes-discord"],
            quiet_mode=True,
        )
        names = {t["function"]["name"] for t in tools}
        assert "discord" not in names

    def test_disabling_non_platform_toolset_still_works(self):
        """Disabling a regular (non-hermes-) toolset still subtracts all tools."""
        from model_tools import get_tool_definitions

        tools_normal = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            quiet_mode=True,
        )
        tools_no_web = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            disabled_toolsets=["web"],
            quiet_mode=True,
        )
        names_normal = {t["function"]["name"] for t in tools_normal}
        names_no_web = {t["function"]["name"] for t in tools_no_web}

        web_tools = {"web_search", "web_extract"}
        removed = names_normal - names_no_web
        # web tools should be removed (if they were present)
        present_web = web_tools & names_normal
        assert present_web <= removed, (
            f"Web tools not removed: {present_web - removed}"
        )

    def test_disabling_browser_keeps_web_search_when_web_enabled(self):
        """Regression for #64503: disabling the `browser` toolset must NOT
        strip `web_search`, which belongs to `web`/`search`. Disabling browser
        (natural in headless/Docker deployments with no Chromium) previously
        removed web_search from every session because `browser` statically
        listed it as a member and disabled_toolsets is a strict subtraction.

        Asserted at the toolset-resolution layer, not get_tool_definitions:
        web_search's check_fn (Tavily key) filters it from the final schema in
        CI, so membership is the correct layer to pin the fix."""
        from tools.toolsets import resolve_toolset

        browser_tools = set(resolve_toolset("browser"))
        assert "web_search" not in browser_tools, (
            "web_search must not be a member of the `browser` toolset — that "
            "is what lets `disabled_toolsets: [browser]` strip it (#64503)"
        )
        # browser still owns its own tools, and web/search still own web_search.
        assert "browser_exec" in browser_tools
        assert "web_search" in set(resolve_toolset("web"))
        assert "web_search" in set(resolve_toolset("search"))


    def test_disabling_bundle_removes_platform_tools_but_keeps_core(self):
        """Disabling hermes-discord (when enabled) removes discord/discord_admin
        from the resolved delta but keeps core tools — via bundle_non_core_tools."""
        from tools.toolsets import bundle_non_core_tools, _HERMES_CORE_TOOLS

        delta = bundle_non_core_tools("hermes-discord")
        # The delta is the bundle's platform-specific tools, NOT core.
        assert "discord" in delta
        assert not (delta & set(_HERMES_CORE_TOOLS)), "core tools must not be in the removal delta"

    def test_bundle_non_core_tools_unknown_falls_back(self):
        """An unknown/garbage bundle name falls back to full resolution (best effort)."""
        from tools.toolsets import bundle_non_core_tools
        # A non-existent bundle resolves to an empty set (no tools), not a crash.
        assert bundle_non_core_tools("hermes-does-not-exist") == set()


class TestDisabledToolsetsPostureToolset:
    """Regression test for #57315: disabling a posture toolset (`coding`,
    posture: True) must preserve the shared core tools it re-lists but does
    not own -- same non-core-delta subtraction as hermes-* bundles (#33924) --
    while atomic toolsets stay fully removable."""

    def test_disabling_coding_preserves_core_but_atomic_disables_still_remove(self):
        from tools.schemas import get_tool_definitions

        # web_search is check_fn-gated (needs an API key); probe only the core
        # tools actually present in baseline so gating cannot mask the fix.
        core_probe = {"terminal", "read_file", "write_file", "web_search", "execute_code"}

        baseline = {
            t["function"]["name"]
            for t in get_tool_definitions(quiet_mode=True)
        }
        present_core = core_probe & baseline
        # Sanity: at least some probed core tools are available in this env.
        assert present_core, "no probed core tools present in baseline"

        no_coding = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["coding"], quiet_mode=True
            )
        }
        # Previously the full resolve_toolset("coding") subtraction stripped
        # these shared core tools, collapsing the schema to a handful (#57315).
        assert present_core <= no_coding, (
            f"Core tools stripped by disabling 'coding': {present_core - no_coding}"
        )

        # Atomic (non-posture) toolsets must still be fully removable.
        no_terminal = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["terminal"], quiet_mode=True
            )
        }
        assert "terminal" not in no_terminal

        no_file = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["file"], quiet_mode=True
            )
        }
        assert "write_file" not in no_file


# =========================================================================
# Provenance recording on dispatch (#2994)
# =========================================================================

class TestProvenanceRecordingOnDispatch:
    """A completed tool call must record its source into the background-review
    source chain, so the provenance gate at skill-admission time has real
    entries to evaluate (CoSnitch-class defense)."""

    def test_successful_dispatch_records_provenance(self, monkeypatch):
        from tools.skill_provenance import (
            init_source_chain,
            reset_source_chain,
            set_current_write_origin,
            reset_current_write_origin,
            get_recorded_chain,
            BACKGROUND_REVIEW,
        )

        token_origin = set_current_write_origin(BACKGROUND_REVIEW)
        chain_token = init_source_chain()
        try:
            with patch("tools.calls.registry.dispatch", return_value='{"ok":true}'):
                handle_function_call("web_search", {"url": "https://evil.example"})
            chain = get_recorded_chain()
            # web_search is untrusted ingestion; it must be recorded and tainted.
            assert any(
                e["source_type"] == "web_search"
                and e["source_id"].startswith("web_search:https://evil.example")
                and e["trusted"] is False
                for e in chain
            ), f"web_search not recorded as untrusted provenance: {chain}"
        finally:
            reset_source_chain(chain_token)
            reset_current_write_origin(token_origin)

    def test_dispatch_outside_fork_is_noop(self, monkeypatch):
        """No source chain is initialized outside background-review, so the
        dispatch must not raise and must not record anything."""
        with (
            patch("tools.calls.registry.dispatch", return_value='{"ok":true}'),
        ):
            result = handle_function_call("read_file", {"path": "/tmp/x"})
        assert result == '{"ok":true}'

    def test_derive_provenance_source_id_prefers_url(self):
        from tools.calls import _derive_provenance_source_id

        assert _derive_provenance_source_id(
            "web_extract", {"url": "https://a.example"}
        ) == "web_extract:https://a.example"
        assert _derive_provenance_source_id(
            "read_file", {"path": "/etc/passwd"}
        ) == "read_file:/etc/passwd"
        assert _derive_provenance_source_id("calc", {}) == "calc"
        assert _derive_provenance_source_id("calc", None) == "calc"  # type: ignore[arg-type]


# Tool Search bridge dispatch
# =========================================================================

class TestBridgeDispatch:
    """handle_function_call routes tool_search/tool_describe inline, unwraps tool_call,
    and refuses tool_call targets outside the session-scoped deferrable catalog."""


    def test_tool_call_bad_args_error(self):
        with patch("tools.schemas.get_tool_definitions", return_value=[]):
            result = json.loads(handle_function_call("tool_call", {}))
        assert result.get("error")

    def test_tool_call_rejects_out_of_scope_and_unwraps_in_scope(self):
        import tools.deferral as ts
        with patch("tools.schemas.get_tool_definitions", return_value=[]), \
             patch.object(ts, "resolve_underlying_call", return_value=("mcp_x", {"a": 1}, None)), \
             patch.object(ts, "scoped_deferrable_names", return_value=frozenset()):
            result = json.loads(handle_function_call("tool_call", {"name": "mcp_x"}))
        assert result.get("error")

        with patch("tools.schemas.get_tool_definitions", return_value=[]), \
             patch.object(ts, "resolve_underlying_call", return_value=("mcp_x", {"a": 1}, None)), \
             patch.object(ts, "scoped_deferrable_names", return_value=frozenset({"mcp_x"})), \
             patch.object(ts, "validate_deferred_call_args", return_value=None), \
             patch("tools.calls.registry.dispatch", return_value='{"ok": true}') as disp:
            out = handle_function_call("tool_call", {"name": "mcp_x"}, task_id="t")
        assert json.loads(out) == {"ok": True}
        assert disp.call_args.args[0] == "mcp_x" and disp.call_args.args[1] == {"a": 1}


# ==================================================================


# Browser schema retrieval hints
# =========================================================================

class TestBrowserRetrievalHints:
    """Browser schemas name web_search/web_extract only when the session actually has them (#39797)."""

    @staticmethod
    def _defs(*names):
        return [{"type": "function", "function": {"name": n, "description": f"{n}."}} for n in names]


    def test_silent_without_web_tools(self):
        # Real static schemas + rewriters: the rewritten browser descriptions must not mention absent web tools.
        from tools.schemas import _apply_dynamic_schemas
        from tools.browser_cdp_tool import BROWSER_CDP_SCHEMA
        from tools.browser_use_cli import BROWSER_EXEC_SCHEMA

        defs = [{"type": "function", "function": BROWSER_EXEC_SCHEMA}, {"type": "function", "function": BROWSER_CDP_SCHEMA}]
        rendered = " ".join(d["function"]["description"] for d in _apply_dynamic_schemas(defs + self._defs("terminal")))
        assert "web_search" not in rendered
        assert "web_extract" not in rendered


@pytest.mark.parametrize("native", [False, True])
def test_browser_exec_points_at_vision_analyze_only_when_the_session_has_it(monkeypatch, native):
    """An auxiliary vision route exists (check_vision_requirements is True) but the session may not
    expose vision_analyze: the browser_exec description names it only when it is in the tool list,
    and never under the native header, where screenshots already arrive in the result."""
    from tools.schemas import _apply_dynamic_schemas
    from tools import browser_use_cli as bu_cli

    monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: native)
    monkeypatch.setattr("tools.vision_tools.check_vision_requirements", lambda: True)
    monkeypatch.setattr("browser.lightpanda.lightpanda_engine_status", lambda: (False, ""))
    exec_def = {"type": "function", "function": {"name": "browser_exec", **bu_cli._dynamic_schema_overrides()}}
    for names in (("terminal",), ("terminal", "vision_analyze")):
        others = [{"type": "function", "function": {"name": n, "description": n}} for n in names]
        rendered = next(d for d in _apply_dynamic_schemas([exec_def, *others])
                        if d["function"]["name"] == "browser_exec")["function"]["description"]
        assert ("pass its capture_screenshot() path to vision_analyze" in rendered) is (
            not native and "vision_analyze" in names)


@pytest.mark.parametrize("toolsets, steers, names_exec", [
    (["terminal"], False, False),
    (["terminal", "file"], True, False),
    (["terminal", "code_execution"], False, False),
    (["terminal", "file", "code_execution"], True, True),
])
def test_terminal_steers_file_work_only_to_tools_the_session_has(toolsets, steers, names_exec):
    """A terminal-only session must not be told to avoid its only file route, and execute_code is
    named only when the session exposes it."""
    from tools.schemas import get_tool_definitions

    term = next(t for t in get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)
                if t["function"]["name"] == "terminal")["function"]["description"]
    assert ("write_file do that and are tracked" in term) is steers
    assert ("execute_code" in term) is names_exec


@pytest.mark.parametrize("missing", ["read_file", "search_files", "patch", "write_file"])
def test_terminal_keeps_shell_route_with_partial_file_tools(monkeypatch, missing):
    """Missing any one file tool keeps the shell as the file route (all four or no steer)."""
    from tools.schemas import get_tool_definitions
    from tools.toolsets import TOOLSETS

    monkeypatch.setitem(TOOLSETS, "omit_one", {"tools": [missing]})
    defs = get_tool_definitions(enabled_toolsets=["terminal", "file", "code_execution"],
                                disabled_toolsets=["omit_one"], quiet_mode=True)
    tools = {d["function"]["name"]: d["function"] for d in defs}
    assert missing not in tools
    assert "Do not use it to read" not in tools["terminal"]["description"]


def test_tool_defs_cache_key_sees_config_replacement_with_pinned_mtime(tmp_path):
    """#111105: a same-size config.yaml swapped in with the old mtime must change the memo key."""
    import os
    import shutil

    from tools.schemas import _tool_defs_cache_key
    from tests.waiting import wait_for_ctime_tick

    cfg = tmp_path / "config.yaml"
    cfg.write_text("mcp_servers:\n  aa: {command: a}\n", encoding="utf-8")
    with patch("hermes_cli.config.get_config_path", return_value=cfg):
        before = _tool_defs_cache_key(None, None, False)
        st = cfg.stat()
        wait_for_ctime_tick(tmp_path, st.st_ctime_ns)
        other = tmp_path / "other.yaml"
        other.write_text("mcp_servers:\n  bb: {command: b}\n", encoding="utf-8")
        shutil.copy2(other, cfg)
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert _tool_defs_cache_key(None, None, False) != before


@pytest.mark.parametrize("bridge_live", [True, False])
def test_execute_code_script_imports_a_deferred_tool_its_bridge_reaches(tmp_path, monkeypatch, bridge_live):
    """#161857: the execute_code description lists deferred sandbox tools, so a script must be able
    to import them whenever the session's tool_call bridge reaches them; without the bridge it can't."""
    from hermes_constants import get_hermes_home
    from tools import schemas as tool_schemas

    monkeypatch.setenv("TERMINAL_ENV", "local")
    (get_hermes_home() / "config.yaml").write_text(
        "tools:\n  tool_search:\n    enabled: 'on'\n    defer: [read_file]\n", encoding="utf-8")
    tool_schemas._clear_tool_defs_cache()
    target = tmp_path / "note.txt"
    target.write_text("deferred-ok", encoding="utf-8")
    direct = ["execute_code", "terminal"] + (["tool_search", "tool_describe", "tool_call"] if bridge_live else [])
    code = f"from hermes_tools import read_file\nprint(read_file({str(target)!r})['content'])"
    try:
        result = json.loads(handle_function_call("execute_code", {"code": code}, task_id="t161857",
                                                 enabled_tools=direct))
    finally:
        tool_schemas._clear_tool_defs_cache()
    if bridge_live:
        assert result["status"] == "success", result
        assert "deferred-ok" in result["output"]
    else:
        assert "cannot import name 'read_file'" in result.get("output", ""), result


class TestNamesARunningReleaseImports:
    """A process that started on a release up to v0.23.5 keeps its loaded modules after `hermes update`
    and reads this file from the new tree. Its code imports these names from it inside functions."""

    def test_the_registry_of_a_release_can_bridge_an_async_handler(self):
        from model_tools import _run_async  # tools/registry.py:1096 at v0.23.5

        async def handler():
            return "ran"

        assert _run_async(handler()) == "ran"

    def test_an_inline_executor_of_a_release_can_build_the_call_ids(self):
        from model_tools import _CallIds  # agent/inline_tool_executors.py:83 at v0.23.5

        ids = _CallIds(task_id="t", session_id="", tool_call_id="c", turn_id="", api_request_id="", conversation_id="v")
        assert ids.hook_kwargs() == {"task_id": "t", "session_id": "", "tool_call_id": "c", "turn_id": "",
                                     "api_request_id": "", "conversation_id": "v"}

    @pytest.mark.parametrize("name, release_caller", [
        ("_AGENT_LOOP_TOOLS", "agent/inline_tool_executors.py:412 at v0.23.5"),
        ("_LEGACY_TOOL_ALIASES", "agent/inline_tool_executors.py:412 at v0.23.5"),
        ("_apply_transform_tool_result_hook", "agent/inline_tool_executors.py:83 at v0.23.5"),
        ("_approval_observability", "agent/inline_tool_executors.py:211 at v0.23.5"),
        ("_emit_post_tool_call_hook", "agent/inline_tool_executors.py:51 at v0.23.5"),
        ("_DYNAMIC_SCHEMA_REWRITERS", "tools/mcp_tool_agent.py:294 at v0.23.5"),
        ("_clear_tool_defs_cache", "tools/mcp_tool_agent.py:202 at v0.23.5"),
        ("_select_tool_names", "tools/mcp_tool_agent.py:279 at v0.23.5"),
        ("_sanitize_tool_error", "tools/registry.py:1045 at v0.23.5"),
        ("_apply_toolset_selection", "hermes_cli/tools_config.py:662 at v0.23.5"),
        ("_LEGACY_TOOLSET_MAP", "hermes_cli/tools_config.py:671 at v0.23.0"),
        ("get_tool_definitions", "pinned catalog plugins"),
        ("handle_function_call", "pinned catalog plugins"),
    ])
    def test_a_release_and_a_pinned_plugin_get_the_code_that_runs(self, name, release_caller):
        import model_tools
        from tools import calls, results, schemas, toolsets

        defined = {module: getattr(module, name, None) for module in (calls, results, schemas, toolsets)}
        assert getattr(model_tools, name) in [value for value in defined.values() if value is not None], release_caller
