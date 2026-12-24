"""usage: to.py SECONDS cmd...  -- portable `timeout` (macOS has none)."""
import os
import signal
import subprocess
import sys

proc = subprocess.Popen(sys.argv[2:], start_new_session=False)
try:
    sys.exit(proc.wait(timeout=int(sys.argv[1])))
except subprocess.TimeoutExpired:
    print(f"TIMEOUT after {sys.argv[1]}s: {sys.argv[2:]}", flush=True)
    proc.kill()
    sys.exit(124)
