"""Closing a store must not import.

``StoreHolder.__del__`` closes at interpreter exit, when the module table is being cleared and a
frozen daemon thread may own the global import lock. An import there deadlocks the exit; CI saw a
passed test process hang until the file timeout killed it.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPT = """
import _imp, os, sys, threading
from pathlib import Path
from persistence.sqlite._registry import acquire

db = acquire(Path(sys.argv[1]))
held = threading.Event()

def hold_import_lock():
    _imp.acquire_lock()
    held.set()
    threading.Event().wait()

threading.Thread(target=hold_import_lock, daemon=True).start()
assert held.wait(10)
for name in [n for n in sys.modules if n.startswith("persistence.sqlite.")]:
    del sys.modules[name]
db.close()
os.write(1, b"closed")
os._exit(0)
"""


def test_closing_a_shared_store_needs_no_import(tmp_path):
    try:
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT, str(tmp_path / "state.db")],
            cwd=REPO_ROOT, capture_output=True, timeout=60, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("close() blocked on the import lock")
    assert done.stdout == b"closed", done.stderr.decode(errors="replace")
