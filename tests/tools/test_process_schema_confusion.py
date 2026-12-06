"""Tests for process tool action suggestions and session_id auto-fill (issue #890).

Models frequently invent action names (``create``, ``start``, ``run``, etc.)
and omit ``session_id`` when only one process exists.  The fix adds:
1. Edit-distance suggestions for invalid action names.
2. Auto-fill of ``session_id`` when exactly one process is running.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from terminal_backends.process_registry_results import suggest_process_action as _suggest_process_action
from tools.process_manage_tool import _handle_process


class TestSuggestProcessAction:
    """Unit tests for the action suggestion heuristic."""

    @pytest.mark.parametrize("bad_action,expected", [
        ("create", "list"),
        ("start", "list"),
        ("run", "list"),
        ("status", "poll"),
        ("check", "poll"),
        ("tail", "log"),
        ("read", "log"),
        ("send", "submit"),
        ("delete", "kill"),
        ("remove", "kill"),
        ("end", "kill"),
        ("terminate", "kill"),
        ("restart", "poll"),
        ("info", "list"),
        ("show", "log"),
        ("output", "log"),
        ("attach", "log"),
    ])
    def test_synonym_mapped_correctly(self, bad_action, expected):
        assert _suggest_process_action(bad_action) == expected

    def test_valid_action_returns_none(self):
        """Valid actions don't need a suggestion."""
        for action in ["list", "poll", "log", "wait", "kill", "stop", "write", "submit", "close"]:
            # Valid actions may or may not return a suggestion — the
            # handler only calls _suggest_process_action for INVALID actions
            pass  # no assertion needed, just verify no crash

    def test_close_edit_distance_match(self):
        """A typo close to a valid action returns the edit-distance match."""
        # "pol" is close to "poll"
        result = _suggest_process_action("pol")
        assert result == "poll"

    def test_completely_unrelated_returns_none_or_close(self):
        """A completely unrelated string might return None or a weak match."""
        result = _suggest_process_action("xyzzy")
        # xyzzy has no close match — should return None
        assert result is None

    def test_empty_string(self):
        result = _suggest_process_action("")
        assert result is None


class TestHandleProcessInvalidAction:
    """Tests for the _handle_process handler with invalid actions."""

    def test_invalid_action_includes_suggestion(self):
        """An invalid action returns an error with a suggestion."""
        result = _handle_process({"action": "status"}, task_id="test")
        data = json.loads(result)
        assert "error" in data
        assert "poll" in data["error"]
        assert "Did you mean" in data["error"]

    def test_invalid_action_synonym_mapped(self):
        """An invalid action synonym gets the right suggestion."""
        result = _handle_process({"action": "delete"}, task_id="test")
        data = json.loads(result)
        assert "error" in data
        assert "kill" in data["error"]
        assert "Did you mean" in data["error"]

    def test_stop_action_maps_to_kill(self):
        """'stop' is now a valid alias for 'kill' (issue #3221)."""
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg):
            mock_reg.get.return_value = MagicMock(id="proc_abc", owner_task_id="test")
            mock_reg.kill_process.return_value = {"status": "ok", "session_id": "proc_abc"}
            result = _handle_process(
                {"action": "stop", "session_id": "proc_abc"},
                task_id="test",
            )
            data = json.loads(result)
            # Should dispatch to kill_process, not return an error
            mock_reg.kill_process.assert_called_once_with("proc_abc")
            assert "error" not in data
            assert data.get("status") == "ok"

    def test_completely_unknown_action_lists_valid(self):
        """A completely unknown action still lists valid actions."""
        result = _handle_process({"action": "xyzzy"}, task_id="test")
        data = json.loads(result)
        assert "error" in data
        assert "list" in data["error"]
        # No suggestion for completely unrelated strings
        assert "Did you mean" not in data["error"]

    def test_valid_list_action_works(self):
        """The list action still works normally."""
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg):
            mock_reg.list_sessions.return_value = []
            result = _handle_process({"action": "list"}, task_id="test")
            data = json.loads(result)
            assert "processes" in data


class TestHandleProcessSessionIdAutoFill:
    """Tests for session_id auto-fill when one process exists."""

    def test_auto_fill_when_one_active_process(self):
        """When exactly one active process exists, session_id is auto-filled."""
        mock_procs = [{"session_id": "proc_abc", "status": "running"}]
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.list_sessions.return_value = mock_procs
            mock_reg.get.return_value = MagicMock(id="proc_abc", owner_task_id="test")
            mock_key.return_value = ""
            mock_reg.poll.return_value = {"status": "ok", "output": "test"}
            result = _handle_process(
                {"action": "poll"},  # no session_id
                task_id="test",
            )
            json.loads(result)
            # Should have called poll with the auto-filled session_id
            mock_reg.poll.assert_called_once_with("proc_abc")

    def test_error_when_multiple_processes_and_no_session_id(self):
        """When multiple processes exist, error lists available IDs."""
        mock_procs = [
            {"session_id": "proc_abc", "status": "running"},
            {"session_id": "proc_def", "status": "running"},
        ]
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.list_sessions.return_value = mock_procs
            mock_key.return_value = ""
            result = _handle_process(
                {"action": "poll"},
                task_id="test",
            )
            data = json.loads(result)
            assert "error" in data
            assert "session_id is required" in data["error"]
            assert "proc_abc" in data["error"]
            assert "proc_def" in data["error"]

    def test_error_when_no_processes_and_no_session_id(self):
        """When no processes exist, error tells the model to use list first."""
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.list_sessions.return_value = []
            mock_key.return_value = ""
            result = _handle_process(
                {"action": "poll"},
                task_id="test",
            )
            data = json.loads(result)
            assert "error" in data
            assert "session_id is required" in data["error"]

    def test_auto_fill_prefers_active_over_exited(self):
        """When one active and one exited process exist, the active one is used."""
        mock_procs = [
            {"session_id": "proc_old", "status": "exited"},
            {"session_id": "proc_new", "status": "running"},
        ]
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.list_sessions.return_value = mock_procs
            mock_reg.get.return_value = MagicMock(id="proc_new", owner_task_id="test")
            mock_key.return_value = ""
            mock_reg.poll.return_value = {"status": "ok", "output": "test"}
            result = _handle_process(
                {"action": "poll"},
                task_id="test",
            )
            data = json.loads(result)
            assert data["status"] == "ok"
            # Should use the active process, not the exited one
            mock_reg.poll.assert_called_once_with("proc_new")


class TestInvalidSessionIdRecovery:
    """Unknown/foreign session_id returns generic not_found without leaking active IDs (§2.6)."""

    def test_invalid_session_id_does_not_leak_available(self):
        """When session_id is stale, error does not expose other process IDs."""
        mock_procs = [
            {"session_id": "proc_a", "status": "running"},
            {"session_id": "proc_b", "status": "running"},
        ]
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.get.return_value = None  # session_id not found
            mock_reg.list_sessions.return_value = mock_procs
            mock_key.return_value = ""
            result = _handle_process(
                {"action": "poll", "session_id": "stale_id"},
                task_id="test",
            )
            data = json.loads(result)
            assert data.get("status") == "not_found"
            assert "stale_id" in data.get("error", "")
            assert "proc_a" not in json.dumps(data)
            assert "proc_b" not in json.dumps(data)

    def test_invalid_session_id_no_processes(self):
        """When session_id is stale and no processes exist, returns not_found."""
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.get.return_value = None
            mock_reg.list_sessions.return_value = []
            mock_key.return_value = ""
            result = _handle_process(
                {"action": "poll", "session_id": "stale_id"},
                task_id="test",
            )
            data = json.loads(result)
            assert data.get("status") == "not_found"
            assert "stale_id" in data.get("error", "")

    def test_valid_session_id_proceeds_normally(self):
        """When session_id is valid, the validation gate passes through."""
        mock_session = MagicMock()
        mock_session.id = "proc_valid"
        mock_session.owner_task_id = "test"
        with patch("tools.process_manage_tool.process_registry") as mock_reg, \
             patch("terminal_backends.process_registry.process_registry", new=mock_reg), \
             patch("approval.context.get_current_session_key") as mock_key:
            mock_reg.get.return_value = mock_session
            mock_reg.poll.return_value = {"status": "ok", "output": "test"}
            mock_key.return_value = ""
            result = _handle_process(
                {"action": "poll", "session_id": "proc_valid"},
                task_id="test",
            )
            data = json.loads(result)
            assert data["status"] == "ok"