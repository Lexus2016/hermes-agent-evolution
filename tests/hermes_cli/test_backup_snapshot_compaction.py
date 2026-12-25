"""The size-capped quick snapshot keeps a state.db that is over the cap only because of free pages."""

import hashlib
import json
import sqlite3
from contextlib import closing

from hermes_cli.backup import _quick_snapshot_root, create_quick_snapshot, restore_quick_snapshot
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

_CAP = 2 << 20
_ROW = 64 << 10


def _make_state_db(home, *, rows: int, delete: bool):
    """A real session store plus *rows* 64 KiB blobs, optionally deleted again (leaving free pages)."""
    home.mkdir()
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    path = home / "state.db"
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "kept-session", "cli")
        seed_messages(store, "kept-session", {"role": "user", "content": "needle survives compaction"})
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE bloat (x BLOB)")
        conn.executemany("INSERT INTO bloat VALUES (zeroblob(?))", [(_ROW,)] * rows)
    if delete:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("DELETE FROM bloat")
    return path


def _snapshot(home):
    snap_id = create_quick_snapshot(label="pre-update", hermes_home=home, max_file_size=_CAP)
    snap_dir = _quick_snapshot_root(home) / snap_id
    return snap_dir, json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))


def _freelist(path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("PRAGMA freelist_count").fetchone()[0]


def test_bloated_db_is_compacted_into_the_snapshot(tmp_path):
    home = tmp_path / "home"
    source = _make_state_db(home, rows=64, delete=True)
    before = (hashlib.sha256(source.read_bytes()).hexdigest(), _freelist(source))
    assert source.stat().st_size > _CAP and before[1] > 0

    snap_dir, meta = _snapshot(home)

    assert "state.db" in meta["files"] and meta["oversized_skipped"] == []
    copy = snap_dir / "state.db"
    assert copy.stat().st_size <= _CAP
    assert not list(snap_dir.glob("state.db-*"))
    with closing(sqlite3.connect(f"{copy.as_uri()}?mode=ro", uri=True)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT content FROM messages").fetchall() == [("needle survives compaction",)]
    assert (hashlib.sha256(source.read_bytes()).hexdigest(), _freelist(source)) == before

    source.unlink()
    assert restore_quick_snapshot(snap_dir.name, hermes_home=home)
    with closing(sqlite3.connect(source)) as conn:
        assert conn.execute("SELECT content FROM messages").fetchall() == [("needle survives compaction",)]


def test_store_with_live_data_over_cap_is_skipped(tmp_path, capsys):
    home = tmp_path / "home"
    _make_state_db(home, rows=64, delete=False)

    snap_dir, meta = _snapshot(home)

    assert meta["oversized_skipped"] == ["state.db"] and "state.db" not in meta["files"]
    assert not list(snap_dir.glob("state.db*"))
    assert "Snapshot: skipping state.db (" in capsys.readouterr().out


def test_copy_still_over_cap_after_compaction_is_removed(tmp_path, capsys):
    # kanban.db has no used-pages pre-check, so it is copied and VACUUMed before the cap rejects it.
    home = tmp_path / "home"
    home.mkdir()
    with closing(sqlite3.connect(home / "kanban.db")) as conn, conn:
        conn.execute("CREATE TABLE t (x BLOB)")
        conn.executemany("INSERT INTO t VALUES (zeroblob(?))", [(_ROW,)] * 64)
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")

    snap_dir, meta = _snapshot(home)

    assert meta["oversized_skipped"] == ["kanban.db"] and "kanban.db" not in meta["files"]
    assert not list(snap_dir.glob("kanban.db*"))
    assert "Snapshot: skipping kanban.db (" in capsys.readouterr().out
