"""A memory write must give up, not hang, while another live process holds the file lock."""

import subprocess
import sys
import threading
from pathlib import Path

from tools.memory_tool import MemoryStore, get_memory_dir

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Takes the store's own lock in a second process and keeps it until stdin closes.
_HOLDER = """
import sys
from pathlib import Path
from tools.memory_tool import MemoryStore

with MemoryStore._file_lock(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.read()
"""


def test_write_times_out_while_another_process_holds_the_lock(monkeypatch):
    store = MemoryStore()
    assert store.add("memory", "seed")["success"]
    memory_file = get_memory_dir() / "MEMORY.md"
    before = memory_file.read_bytes()
    monkeypatch.setattr(MemoryStore, "_LOCK_TIMEOUT_SECONDS", 0.5, raising=False)

    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(memory_file)],
        cwd=_REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    outcome: list = []

    def write():
        try:
            outcome.append(store.add("memory", "blocked"))
        except TimeoutError as exc:
            outcome.append(exc)

    # Daemons: an unbounded lock wait must fail this test, not hang the runner.
    writer = threading.Thread(target=write, daemon=True)
    ready: list = []
    reader = threading.Thread(target=lambda: ready.append(holder.stdout.readline()), daemon=True)
    try:
        reader.start()
        reader.join(timeout=30)
        assert ready == ["held\n"]
        writer.start()
        writer.join(timeout=5)
        assert not writer.is_alive(), "memory write is still waiting for the held lock"
        assert isinstance(outcome[0], TimeoutError)
        assert "MEMORY.md.lock" in str(outcome[0])
        assert memory_file.read_bytes() == before
    finally:
        holder.kill()
        holder.wait(timeout=10)
        if writer.ident is not None:
            writer.join(timeout=5)
        holder.stdin.close()
        holder.stdout.close()

    # The dead holder released the lock: the same store writes again.
    assert store.add("memory", "after")["success"]
