"""Tests for scripts/evolution_hydra_gate.py — wake-gate that checks for
today's research output, GitHub write access, the pipeline halt-state and
execution capability."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE = REPO_ROOT / "scripts" / "evolution_hydra_gate.py"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evolution_hydra_gate as hydra


class TestCheckHalt:
    def test_halt_file_exists(self, tmp_path):
        halt_file = tmp_path / "halt-state.txt"
        halt_file.write_text("HALTED\n", encoding="utf-8")
        halted, returned_path = hydra._check_halt(tmp_path)
        assert halted is True
        assert returned_path == halt_file

    def test_no_halt_file(self, tmp_path):
        halted, returned_path = hydra._check_halt(tmp_path)
        assert halted is False
        assert returned_path == tmp_path / "halt-state.txt"

    def test_oserror_fail_open(self, tmp_path):
        # A path that raises on exists() should be treated as not-halted.
        class BadPath(type(tmp_path)):
            def exists(self):
                raise OSError("permission denied")

        bad_path = BadPath(tmp_path)
        halted, _returned_path = hydra._check_halt(bad_path)
        assert halted is False


class TestMainHalt:
    def test_halt_file_prevents_wake_even_with_fresh_material(
        self, tmp_path, capsys, monkeypatch
    ):
        """A set halt-state must suppress the agent regardless of pool freshness."""
        monkeypatch.setenv("EVOLUTION_PROFILE_DIR", str(tmp_path))
        (tmp_path / "halt-state.txt").write_text("HALTED\n", encoding="utf-8")
        # No research output for today, so the gate would otherwise wake.

        with patch.object(
            hydra, "_check_github_write_access", return_value=(True, "ok")
        ):
            rc = hydra.main()

        assert rc == 0
        out = capsys.readouterr().out
        assert "HALTED" in out
        last_line = out.strip().splitlines()[-1]
        assert json.loads(last_line) == {"wakeAgent": False}


class TestEnvCapability:
    def test_env_capability_present(self, monkeypatch):
        """P-001: an environment with git on PATH is capable."""
        import subprocess as _sp

        class _FakeRun:
            def __init__(self, out):
                self.returncode = 0
                self.stdout = out

        monkeypatch.setattr(_sp, "run", lambda *a, **k: _FakeRun("True\n"))
        capable, reason = hydra._check_env_capability()
        assert capable is True
        assert "git on PATH" in reason

    def test_env_capability_absent_blocks(self, monkeypatch):
        """P-001: positive evidence of absence (git NOT on PATH) → BLOCKED."""
        import subprocess as _sp

        class _FakeRun:
            def __init__(self, out):
                self.returncode = 0
                self.stdout = out

        monkeypatch.setattr(_sp, "run", lambda *a, **k: _FakeRun("False\n"))
        capable, reason = hydra._check_env_capability()
        assert capable is False
        assert "no execution capability" in reason

    def test_env_capability_fail_open(self, monkeypatch):
        """P-001: a probe error must NOT block (fail-open)."""
        import subprocess as _sp

        def _boom(*a, **k):
            raise _sp.TimeoutExpired(cmd="x", timeout=10)

        monkeypatch.setattr(_sp, "run", _boom)
        capable, reason = hydra._check_env_capability()
        assert capable is True
        assert "fail-open" in reason


class TestOnlyResearchWakesHydra:
    def test_overdue_stages_with_own_cron_do_not_wake_but_research_does(
        self, tmp_path, capsys, monkeypatch
    ):
        """Introspection/issues need a terminal the Hydra lacks: their overdue
        output must not wake it, missing research still must."""
        monkeypatch.setenv("EVOLUTION_PROFILE_DIR", str(tmp_path))
        old_ts = time.time() - 48 * 3600
        for stage in ("introspection", "issues"):
            (tmp_path / stage).mkdir()
            old = tmp_path / stage / "2000-01-01.json"
            old.write_text("{}", encoding="utf-8")
            os.utime(old, (old_ts, old_ts))
        (tmp_path / "research").mkdir()
        research = tmp_path / "research" / f"{hydra._today()}.md"
        research.write_text("findings", encoding="utf-8")

        with patch.object(
            hydra, "_check_github_write_access", return_value=(True, "ok")
        ):
            hydra.main()
            settled = capsys.readouterr().out
            research.rename(research.with_name("2000-01-01.md"))
            hydra.main()
            overdue = capsys.readouterr().out

        assert json.loads(settled.strip().splitlines()[-1]) == {"wakeAgent": False}
        assert json.loads(overdue.strip().splitlines()[-1]) == {"wakeAgent": True}


class TestTodayUtc:
    """#2664: ``_today()`` must derive the gate date from UTC, not the naive
    local clock. In UTC+ timezones a local date drift near midnight fired
    spurious wakes / mislabeled the gate day."""

    def test_today_uses_utc_date_when_local_is_ahead(self):
        import datetime as _dt

        class _FakeDatetime(_dt.datetime):
            @classmethod
            def now(cls, tz=None):
                if tz is _dt.UTC:
                    # 2026-08-17 22:30 UTC — the fixed code asks for UTC.
                    return cls(2026, 8, 17, 22, 30, tzinfo=_dt.UTC)
                # Naive local clock in UTC+2: already 2026-08-18 00:30 — the
                # buggy code (datetime.now().date()) would mislabel the day.
                return cls(
                    2026, 8, 18, 0, 30, tzinfo=_dt.timezone(_dt.timedelta(hours=2))
                )

        with patch.object(hydra, "datetime", _FakeDatetime):
            assert hydra._today() == "2026-08-17"

    def test_today_uses_utc_date_when_local_is_behind(self):
        import datetime as _dt

        class _FakeDatetime(_dt.datetime):
            @classmethod
            def now(cls, tz=None):
                if tz is _dt.UTC:
                    # 2026-08-17 01:30 UTC — still the 17th.
                    return cls(2026, 8, 17, 1, 30, tzinfo=_dt.UTC)
                # Local clock in UTC-10: still 2026-08-16 15:30.
                return cls(
                    2026, 8, 16, 15, 30, tzinfo=_dt.timezone(_dt.timedelta(hours=-10))
                )

        with patch.object(hydra, "datetime", _FakeDatetime):
            assert hydra._today() == "2026-08-17"


class TestTimeTriggerResilience3380:
    """#3380: the time trigger must not perpetually wake when a canonical stage
    output exists for today with a backdated mtime."""

    def test_backdated_mtime_today_output_does_not_fire_overdue(
        self, tmp_path, capsys, monkeypatch
    ):
        """research/{today}.md exists with 48h-old mtime — must NOT fire 'research overdue'."""
        monkeypatch.setenv("EVOLUTION_PROFILE_DIR", str(tmp_path))
        # Create output for all stages
        for stage in (
            "research",
            "issues",
            "introspection",
            "analysis",
            "implementation",
            "integration",
            "upstream-sync",
        ):
            d = tmp_path / stage
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{hydra._today()}.md"
            f.write_text("{}", encoding="utf-8")
            # Backdate research output to 48 hours ago
            if stage == "research":
                old_ts = time.time() - (48 * 3600)
                os.utime(f, (old_ts, old_ts))

        with patch.object(
            hydra, "_check_github_write_access", return_value=(True, "ok")
        ):
            rc = hydra.main()
            out = capsys.readouterr().out

        assert rc == 0
        assert "research overdue" not in out
        assert json.loads(out.strip().splitlines()[-1]) == {"wakeAgent": False}

    def test_suffixed_today_output_recognized(self, tmp_path):
        """Suffixed files like {today}-tick2.md must be included in _today_paths."""
        d = tmp_path / "research"
        d.mkdir(parents=True, exist_ok=True)
        f_tick2 = d / f"{hydra._today()}-tick2.md"
        f_tick2.write_text("{}", encoding="utf-8")

        paths = hydra._today_paths(tmp_path, "research")
        assert f_tick2 in paths

