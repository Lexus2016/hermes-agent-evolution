"""scripts/introspection_extract.py reads SessionDB sessions through the storage contracts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from introspection_extract import _iter_state_db, _state_db_session_signals
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def test_failed_tool_call_is_attributed_to_its_tool(tmp_path):
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "s1", "cli", end_reason="cli_close")
        seed_messages(
            store,
            "s1",
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"exit_code": 1, "error": "boom"}'},
        )

    ((session_id, messages),) = list(_iter_state_db(tmp_path / "state.db"))

    assert session_id == "s1"
    assert _state_db_session_signals(messages)["tool_failures"] == {"terminal": 1}


def test_unreadable_store_is_skipped(tmp_path):
    broken = tmp_path / "state.db"
    broken.write_bytes(b"not a database" * 100)

    assert list(_iter_state_db(broken)) == []
