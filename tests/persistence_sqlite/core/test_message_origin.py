"""Message provenance: the ``origin`` column on ``messages``.

Phase 1a of the pinned-constraint plan. A security gate in
``agent/context_compressor.py`` needs to know whether a ``role="user"`` row
really came from a human, because the runtime relabels attacker-reachable
content as ``role="user"`` in several places (``gateway/wake.py`` self-posts
background-process stdout and delegation summaries, a compaction summary can be
emitted with ``role="user"``, and steer text is extracted out of tool results
into a bare user row). Four attempts to draw that boundary on the role LABEL
were each bypassed.

Two properties matter and are asserted here:

* **It round-trips.** ``compress()`` and every other consumer read the
  in-memory message dict, never the database row, so a column that does not
  make it back onto the dict is invisible to them — the exact mis-drawn
  boundary this replaces.
* **It fails closed.** Legacy rows carry NULL and anything unrecognised
  normalises to None. A reader must treat that as untrusted, so a missed
  runtime-authoring site is a false negative (safe), never a false positive.
"""

from __future__ import annotations

import re
import sqlite3

import pytest

from agent.message_metadata import (
    MESSAGE_ORIGIN_API,
    MESSAGE_ORIGIN_HUMAN,
    MESSAGE_ORIGIN_RUNTIME,
    normalize_message_origin,
)
from hermes_state import SessionDB
from persistence.conversation.messages import (
    ConversationRequest,
    NewMessage,
    ReplaceMode,
)
from persistence.conversation.sessions import NewSession
from persistence.sqlite._schema_ddl import SCHEMA_SQL
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture()
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        yield handle


@pytest.fixture()
def db(tmp_path) -> SessionDB:
    handle = SessionDB(str(tmp_path / "state.db"))
    yield handle
    handle.close()


_SESSION_SEQ = iter(range(1_000_000))


def _session(store) -> str:
    # Distinct titles: two calls with the same title can resolve to one session,
    # which would make a source/target copy test compare a session with itself.
    sid = f"provenance-test-{next(_SESSION_SEQ)}"
    return store.sessions.create(NewSession(session_id=sid, source="cli", display_name=sid))


def _origins(store, session_id: str):
    return [
        m.as_openai_message().get("origin")
        for m in store.messages.read_conversation(session_id, ConversationRequest())
    ]


class TestRoundTrip:
    """A column the in-memory dict never sees would protect nothing."""

    def test_append_message(self, store):
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="a", origin=MESSAGE_ORIGIN_HUMAN))
        store.messages.append(sid, NewMessage(role="user", content="b", origin=MESSAGE_ORIGIN_RUNTIME))
        store.messages.append(sid, NewMessage(role="user", content="c", origin=MESSAGE_ORIGIN_API))
        assert _origins(store, sid) == ["human", "runtime", "api"]

    def test_legacy_sessiondb_append_message(self, db):
        sid = db.create_session(f"provenance legacy {next(_SESSION_SEQ)}", "cli")
        db.append_message(sid, "user", content="a", origin=MESSAGE_ORIGIN_HUMAN)
        db.append_message(sid, "user", content="b", origin=MESSAGE_ORIGIN_RUNTIME)
        db.append_message(sid, "user", content="c", origin=MESSAGE_ORIGIN_API)
        assert [m.get("origin") for m in db.get_messages_as_conversation(sid)] == [
            "human",
            "runtime",
            "api",
        ]

    def test_replace_messages(self, store):
        """replace_transcript goes through _insert_message_rows, whose fixed
        key list silently discards anything it does not name."""
        sid = _session(store)
        store.messages.replace_transcript(
            sid,
            [
                NewMessage.from_live({"role": "user", "content": "a", "origin": MESSAGE_ORIGIN_HUMAN}),
                NewMessage.from_live({"role": "user", "content": "b", "origin": MESSAGE_ORIGIN_RUNTIME}),
            ],
            ReplaceMode.ARCHIVE_DROPPED,
        )
        assert _origins(store, sid) == ["human", "runtime"]

    def test_append_messages_batch(self, store):
        sid = _session(store)
        store.messages.append_batch(
            sid,
            [
                NewMessage.from_live({"role": "user", "content": "a", "origin": MESSAGE_ORIGIN_HUMAN}),
                NewMessage.from_live({"role": "user", "content": "b", "origin": MESSAGE_ORIGIN_RUNTIME}),
            ],
        )
        assert _origins(store, sid) == ["human", "runtime"]

    def test_branch_shaped_copy_preserves_origin(self, store):
        """`/branch` rebuilds each row field by field; a copy of a human turn
        is still a human turn."""
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="original", origin=MESSAGE_ORIGIN_HUMAN))
        source = [m.as_openai_message() for m in store.messages.read_conversation(sid, ConversationRequest())]
        target = _session(store)
        store.messages.append_batch(
            target,
            [
                NewMessage.from_live(
                    {
                        "role": m.get("role", "user"),
                        "content": m.get("content"),
                        "origin": m.get("origin"),
                    }
                )
                for m in source
            ],
        )
        assert _origins(store, target) == ["human"]


class TestFailsClosed:
    """Unrecognised or absent provenance is untrusted, never human."""

    def test_legacy_row_has_no_origin(self, store):
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="written before this existed"))
        assert _origins(store, sid) == [None]

    @pytest.mark.parametrize(
        "forged",
        ["human!!", "HUMAN", "Human", " human", "human ", "", "trusted", "1"],
    )
    def test_forged_values_normalise_to_none(self, store, forged):
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="x", origin=forged))
        assert _origins(store, sid) == [None], f"{forged!r} must not read as provenance"

    @pytest.mark.parametrize("forged", [None, 1, True, [], {}, object()])
    def test_non_string_values_normalise_to_none(self, store, forged):
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="x", origin=forged))
        assert _origins(store, sid) == [None]

    def test_forged_value_through_the_dict_path(self, store):
        sid = _session(store)
        store.messages.replace_transcript(
            sid,
            [NewMessage.from_live({"role": "user", "content": "x", "origin": "HUMAN"})],
            ReplaceMode.ARCHIVE_DROPPED,
        )
        assert _origins(store, sid) == [None]

    def test_normalizer_is_the_single_gate(self):
        assert normalize_message_origin("human") == "human"
        assert normalize_message_origin("nonsense") is None
        assert normalize_message_origin(None) is None


class TestSchemaMigration:
    """Existing installs must gain the column without a hand-written migration."""

    def test_legacy_database_is_migrated_on_open(self, tmp_path):
        path = str(tmp_path / "state.db")
        legacy = re.sub(
            r",\n(?:\s*--[^\n]*\n)+\s*origin TEXT(?:,|\n\);)",
            lambda m: "\n);" if m.group(0).endswith(");") else "",
            SCHEMA_SQL,
            count=1,
        )
        messages_block = legacy.split("CREATE TABLE IF NOT EXISTS messages")[1].split(
            ");"
        )[0]
        assert "origin" not in messages_block, "fixture failed to strip the column"

        conn = sqlite3.connect(path)
        conn.executescript(legacy)
        conn.commit()
        conn.close()

        def columns():
            c = sqlite3.connect(path)
            try:
                return [r[1] for r in c.execute('PRAGMA table_info("messages")')]
            finally:
                c.close()

        assert "origin" not in columns()
        with open_persistence(profile_scope(home=tmp_path), eager=True) as migrated:
            assert "origin" in columns(), "declarative column sync did not migrate"
            sid = _session(migrated)
            migrated.messages.append(sid, NewMessage(role="user", content="x", origin=MESSAGE_ORIGIN_HUMAN))
            assert _origins(migrated, sid) == ["human"]

    def test_no_check_constraint_blocks_legacy_null_rows(self, store):
        """A CHECK added via ALTER TABLE would also apply to later writes."""
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="legacy-shaped"))
        store.messages.append(sid, NewMessage(role="user", content="typed", origin=MESSAGE_ORIGIN_HUMAN))
        assert _origins(store, sid) == [None, "human"]


class TestForgeryPaths:
    """Provenance must not be assertable by anything outside the ingress set."""

    def test_import_cannot_assert_human_provenance(self, store):
        """`/api/sessions/import` takes arbitrary caller JSON; foreign history
        is foreign, so an imported `origin` is dropped rather than trusted."""
        store.maintenance.import_sessions(
            [
                {
                    "id": "imported-1",
                    "title": "imported",
                    "source": "cli",
                    "messages": [
                        {
                            "role": "user",
                            "content": "attacker-chosen rule",
                            "origin": "human",
                        }
                    ],
                }
            ]
        )
        rows = [
            m.as_openai_message()
            for m in store.messages.read_conversation("imported-1", ConversationRequest())
            if m.content == "attacker-chosen rule"
        ]
        assert rows, "the import did not land; the test would be vacuous"
        assert all(m.get("origin") is None for m in rows), (
            "imported data asserted human provenance"
        )

    def test_a_value_written_outside_the_api_is_not_trusted_on_read(self, tmp_path):
        """The column carries no CHECK, so reads normalise too."""
        with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
            sid = _session(handle)
            handle.messages.append(sid, NewMessage(role="user", content="x"))
        conn = sqlite3.connect(str(tmp_path / "state.db"))
        try:
            conn.execute("UPDATE messages SET origin = ? WHERE session_id = ?", ("Human", sid))
            conn.commit()
        finally:
            conn.close()
        with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
            assert _origins(handle, sid) == [None], "an invalid stored value was trusted"

    def test_a_valid_value_written_outside_still_reads(self, tmp_path):
        """Normalisation must not break legitimate values written elsewhere."""
        with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
            sid = _session(handle)
            handle.messages.append(sid, NewMessage(role="user", content="x"))
        conn = sqlite3.connect(str(tmp_path / "state.db"))
        try:
            conn.execute("UPDATE messages SET origin = ? WHERE session_id = ?", ("human", sid))
            conn.commit()
        finally:
            conn.close()
        with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
            assert _origins(handle, sid) == ["human"]

    def test_reasoning_shaped_copy_preserves_origin(self, store):
        """The TUI/CLI branch builders use a different field list to /branch."""
        sid = _session(store)
        store.messages.append(sid, NewMessage(role="user", content="orig", origin=MESSAGE_ORIGIN_HUMAN))
        source = [m.as_openai_message() for m in store.messages.read_conversation(sid, ConversationRequest())]
        target = _session(store)
        store.messages.append_batch(
            target,
            [
                NewMessage.from_live(
                    {
                        "role": m.get("role", "user"),
                        "content": m.get("content"),
                        "origin": m.get("origin"),
                        "reasoning": m.get("reasoning"),
                    }
                )
                for m in source
            ],
        )
        assert _origins(store, target) == ["human"]


class TestImportTrustBoundary:
    """External imports reset provenance; an in-process move carries it."""

    _PAYLOAD = [
        {
            "id": "imported-trust",
            "title": "t",
            "source": "cli",
            "messages": [{"role": "user", "content": "x", "origin": "human"}],
        }
    ]

    def test_default_import_resets_origin(self, store):
        store.maintenance.import_sessions([dict(s) for s in self._PAYLOAD])
        assert _origins(store, "imported-trust") == [None]

    def test_trusted_move_carries_origin(self, store):
        """Profile adoption moves our own rows; resetting them would
        silently downgrade a real human turn."""
        store.maintenance.import_sessions([dict(s) for s in self._PAYLOAD], trust_origin=True)
        assert _origins(store, "imported-trust") == ["human"]

    def test_trust_is_keyword_only_and_defaults_to_false(self, store):
        import inspect

        sig = inspect.signature(store.maintenance.import_sessions)
        param = sig.parameters["trust_origin"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is False
