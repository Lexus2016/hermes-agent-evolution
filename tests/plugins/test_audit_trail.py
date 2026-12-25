"""Behaviour of the bundled ``audit_trail`` plugin, driven through the real plugin manager.

The plugin is on by default: the temp home's config.yaml does not list it in ``plugins.enabled``, and only
``plugins.disabled`` switches it off. Loading is ``discover_plugins(force=True)``. Tool calls go through
``tools.calls.handle_function_call`` (real dispatch, real post_tool_call emission) against a probe tool in
the real registry. Delegation payloads go through ``hermes_cli.plugins.invoke_hook``. Readback runs ``hermes audit ...`` through the real
top-level parser (``hermes_cli.main._build_cli_parser``), so the command is parsed and run as the CLI runs it.
"""

from __future__ import annotations

import hashlib
import json
import sys

import hermes_yaml as yaml
import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli.main import _build_cli_parser
from tools import calls as call_path
from tools.registry import registry

PROBE_TOOL = "audit_probe_echo"


@pytest.fixture(scope="module", autouse=True)
def _register_probe_tool():
    def _handler(args, **_kwargs):
        if args.get("fail"):
            return json.dumps({"error": "probe asked to fail"})
        return json.dumps({"ok": True, "echo": args.get("msg", "")})

    registry.register(
        name=PROBE_TOOL,
        toolset="audit_probe",
        schema={
            "name": PROBE_TOOL,
            "description": "Test probe for the audit trail",
            "parameters": {
                "type": "object",
                "properties": {"msg": {"type": "string"}, "fail": {"type": "boolean"}},
            },
        },
        handler=_handler,
    )


@pytest.fixture(autouse=True)
def _audit_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["disk-cleanup"]}}))
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins(force=True)
    yield home
    plugins_mod._reset_plugin_managers_for_tests()


def _log_path(home):
    return home / "logs" / "audit-trail.jsonl"


def _cli(capsys, monkeypatch, *argv: str) -> str:
    """Run ``hermes <argv>`` through the real top-level parser and return its stdout."""
    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    parser, _ = _build_cli_parser()
    args = parser.parse_args(list(argv))
    args.func(args)
    return capsys.readouterr().out


def _events(capsys, monkeypatch, *extra: str) -> list[dict]:
    return json.loads(_cli(capsys, monkeypatch, "audit", "list", "--json", *extra))


def test_plugin_loads_through_the_real_manager_and_registers_its_surface():
    manager = plugins_mod.get_plugin_manager()
    loaded = manager._plugins["audit_trail"]
    assert loaded.enabled, loaded.error
    assert "audit" in manager._cli_commands
    assert plugins_mod.has_hook("post_tool_call")
    assert plugins_mod.has_hook("subagent_stop")


def test_plugins_disabled_keeps_it_unloaded(monkeypatch, _audit_home):
    (_audit_home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"disabled": ["audit_trail"]}}))
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins(force=True)

    call_path.handle_function_call(PROBE_TOOL, {"msg": "quiet"}, task_id="t-0", session_id="sess-0")

    assert not plugins_mod.get_plugin_manager()._plugins["audit_trail"].enabled
    assert not _log_path(_audit_home).exists()
    monkeypatch.setattr(sys, "argv", ["hermes", "audit", "list"])
    parser, _ = _build_cli_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["audit", "list"])


def test_tool_call_is_logged_and_read_back_through_hermes_audit(capsys, monkeypatch):
    result = call_path.handle_function_call(
        PROBE_TOOL, {"msg": "hi"}, task_id="task-1", session_id="sess-1", tool_call_id="call-1",
    )
    assert json.loads(result)["echo"] == "hi"

    (event,) = _events(capsys, monkeypatch, "--session-id", "sess-1")
    assert event["event_type"] == "action"
    assert event["tool_name"] == PROBE_TOOL
    assert event["session_id"] == "sess-1"
    assert event["task_id"] == "task-1"
    assert event["status"] == "success"
    expected_digest = hashlib.sha256(json.dumps({"msg": "hi"}, sort_keys=True).encode("utf-8")).hexdigest()
    assert event["inputs_digest"] == expected_digest
    assert "echo" in event["metadata"]["result"]

    assert "(1 events verified)" in _cli(capsys, monkeypatch, "audit", "verify")
    assert f"[success] {PROBE_TOOL}" in _cli(capsys, monkeypatch, "audit", "show", "sess-1")


def test_failed_tool_call_is_logged_as_failure(capsys, monkeypatch):
    call_path.handle_function_call(
        PROBE_TOOL, {"fail": True}, task_id="task-2", session_id="sess-2", tool_call_id="call-2",
    )

    (event,) = _events(capsys, monkeypatch, "--session-id", "sess-2")
    assert event["status"] == "failure"
    assert "probe asked to fail" in event["metadata"]["error"]


def test_subagent_stop_logs_one_delegation_under_the_parent_session(capsys, monkeypatch):
    plugins_mod.invoke_hook(
        "subagent_stop",
        parent_session_id="sess-parent",
        parent_turn_id="turn-1",
        child_session_id="child-1",
        child_role="leaf",
        child_summary="done",
        child_status="completed",
        tool_call_history=[],
        duration_ms=1500,
    )

    (event,) = _events(capsys, monkeypatch, "--event-type", "delegation")
    assert event["session_id"] == "sess-parent"
    assert event["task_id"] == "child-1"
    assert event["tool_name"] == "delegate_task"
    assert event["status"] == "success"
    assert event["metadata"] == {"status": "completed", "child_role": "leaf", "duration_seconds": 1.5}


def _fork_line(prev_hash: str, record: dict) -> tuple[str, str]:
    """One log line exactly as the fork wrote it: payload is the sorted JSON of the record,
    hash is sha256(prev_hash + payload). Returns (line, hash)."""
    payload = json.dumps(record, sort_keys=True)
    entry_hash = hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()
    entry = {"ts": record["ts"], "prev_hash": prev_hash, "payload": payload, "hash": entry_hash}
    return json.dumps(entry, sort_keys=True), entry_hash


def test_existing_fork_log_stays_readable_and_the_chain_extends(capsys, monkeypatch, _audit_home):
    old_record = {
        "event_id": "old-1", "event_type": "action", "session_id": "sess-old", "task_id": None,
        "parent_event_id": None, "tool_name": "read_file", "inputs_digest": None,
        "artifact_refs": [], "validation_refs": [], "status": "success", "metadata": {}, "ts": 1700000000,
    }
    old_line, old_head = _fork_line("genesis", old_record)
    log = _log_path(_audit_home)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(old_line + "\n", encoding="utf-8")

    call_path.handle_function_call(PROBE_TOOL, {"msg": "after"}, task_id="t-3", session_id="sess-new")

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["prev_hash"] == old_head
    assert "(2 events verified)" in _cli(capsys, monkeypatch, "audit", "verify")
    listed = [e["tool_name"] for e in _events(capsys, monkeypatch)]
    assert listed == [PROBE_TOOL, "read_file"]
    assert "[success] read_file" in _cli(capsys, monkeypatch, "audit", "show", "sess-old")


def test_edited_entry_breaks_verification(capsys, monkeypatch, _audit_home):
    call_path.handle_function_call(PROBE_TOOL, {"msg": "one"}, task_id="t-4", session_id="sess-4")
    log = _log_path(_audit_home)
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    entry["payload"] = entry["payload"].replace('"success"', '"denied"')
    log.write_text(json.dumps(entry, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        _cli(capsys, monkeypatch, "audit", "verify")
    assert exit_info.value.code == 1
    assert "FAILED at entry 0" in capsys.readouterr().err


def test_security_audit_disabled_in_config_records_nothing(_audit_home):
    (_audit_home / "config.yaml").write_text(yaml.safe_dump({
        "security": {"audit": {"enabled": False}},
    }))

    call_path.handle_function_call(PROBE_TOOL, {"msg": "silent"}, task_id="t-5", session_id="sess-5")

    assert not _log_path(_audit_home).exists()
