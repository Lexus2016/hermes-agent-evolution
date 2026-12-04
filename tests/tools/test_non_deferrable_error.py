"""Tests for the non-deferrable / out-of-scope tool_call error path (#1392)."""
from __future__ import annotations

from tools.tool_search import resolve_underlying_call
from tools.tool_search_validation import not_deferrable_error, session_unavailable_error


class TestNonDeferrableError:
    """Verify session-scoped unavailable & direct-call errors stay actionable."""

    def test_terminal_unavailable_explains_and_advises_proceeding(self):
        from tools.registry import discover_builtin_tools

        discover_builtin_tools()
        msg = session_unavailable_error("terminal", frozenset({"read_file", "write_file", "patch"}))
        assert msg is not None
        assert "terminal" in msg
        assert "not available" in msg

    def test_terminal_available_says_call_directly(self):
        assert session_unavailable_error("terminal", frozenset({"terminal", "read_file"})) is None
        msg = not_deferrable_error("terminal", frozenset({"terminal", "read_file"}))
        assert "directly" in msg.lower()
        assert "tool_call" in msg

    def test_unknown_tool_names_tool_explicitly(self):
        msg = not_deferrable_error("completely_bogus_tool", frozenset({"read_file"}))
        assert "completely_bogus_tool" in msg
        assert "not a deferrable tool" in msg
        assert "tool_search" in msg

    def test_missing_core_tool_never_told_call_directly(self):
        msg = not_deferrable_error("read_file", frozenset({"terminal"}))
        assert "not available" in msg
        assert "call it directly" not in msg.lower()


class TestResolveUnderlyingCallError:
    """Integration: resolve_underlying_call returns enriched errors."""

    def test_terminal_returns_enriched_error(self):
        _name, _args, err = resolve_underlying_call(
            {"name": "terminal", "arguments": {}},
            frozenset({"read_file"}),
        )
        assert err is not None
        assert "not available" in err

    def test_unknown_tool_returns_error(self):
        _name, _args, err = resolve_underlying_call({"name": "xx_not_a_tool", "arguments": {}})
        assert err is not None and "not a deferrable" in err

    def test_available_core_tool_mentions_direct_call(self):
        _name, _args, err = resolve_underlying_call(
            {"name": "read_file", "arguments": {}},
            frozenset({"read_file"}),
        )
        assert err is not None
        assert "directly" in err.lower()
